; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6), i32, i32, i32)

declare { <64 x i32>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64i32(ptr addrspace(6), i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_idx_topk_merge_reg_1(ptr addrspace(6) %0, i32 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 99456
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 49984
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 24576
  %6 = getelementptr i16, ptr addrspace(6) %0, i64 81920
  %7 = getelementptr i32, ptr addrspace(6) %0, i64 8192
  br label %8

8:                                                ; preds = %aivscope.latch, %2
  %9 = phi i64 [ %57, %aivscope.latch ], [ 0, %2 ]
  %10 = icmp slt i64 %9, 1
  br i1 %10, label %11, label %58

11:                                               ; preds = %8
  %12 = getelementptr i16, ptr addrspace(6) %3, i64 0
  %13 = getelementptr i32, ptr addrspace(6) %4, i64 0
  %14 = getelementptr i16, ptr addrspace(6) %0, i64 0
  %15 = getelementptr i32, ptr addrspace(6) %5, i64 0
  %16 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 64)
  %17 = extractvalue { <256 x i1>, i32 } %16, 0
  %18 = extractvalue { <256 x i1>, i32 } %16, 1
  %19 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  br label %20

20:                                               ; preds = %27, %11
  %21 = phi i16 [ %36, %27 ], [ 0, %11 ]
  %22 = phi ptr addrspace(6) [ %30, %27 ], [ %12, %11 ]
  %23 = phi ptr addrspace(6) [ %33, %27 ], [ %13, %11 ]
  %24 = phi ptr addrspace(6) [ %34, %27 ], [ %14, %11 ]
  %25 = phi ptr addrspace(6) [ %35, %27 ], [ %15, %11 ]
  %26 = icmp slt i16 %21, 8
  br i1 %26, label %27, label %37

27:                                               ; preds = %20
  %28 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %22, i32 128, i32 0, i32 1)
  %29 = extractvalue { <128 x i16>, ptr addrspace(6) } %28, 0
  %30 = extractvalue { <128 x i16>, ptr addrspace(6) } %28, 1
  %31 = call { <64 x i32>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64i32(ptr addrspace(6) %23, i32 256, i32 0, i32 1)
  %32 = extractvalue { <64 x i32>, ptr addrspace(6) } %31, 0
  %33 = extractvalue { <64 x i32>, ptr addrspace(6) } %31, 1
  %34 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128i16(<128 x i16> %29, ptr addrspace(6) %24, i32 128, i32 1, i32 1, <256 x i1> %17)
  %35 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32> %32, ptr addrspace(6) %25, i32 256, i32 2, i32 1, <256 x i1> %19)
  %36 = add i16 %21, 1
  br label %20

37:                                               ; preds = %20
  %38 = sext i32 %1 to i64
  call void @llvm.hivm.mem.bar.vst.vld()
  br label %39

39:                                               ; preds = %42, %37
  %40 = phi i64 [ %55, %42 ], [ 0, %37 ]
  %41 = icmp slt i64 %40, %38
  br i1 %41, label %42, label %56

42:                                               ; preds = %39
  %43 = mul i64 %40, 64
  %44 = mul i64 %43, 2
  %45 = getelementptr i8, ptr addrspace(6) %6, i64 %44
  %46 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %45, i32 0, i32 0, i32 0)
  %47 = mul i64 %43, 4
  %48 = getelementptr i8, ptr addrspace(6) %7, i64 %47
  %49 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %48, i32 0, i32 0, i32 0)
  %50 = add i64 %43, 512
  %51 = mul i64 %50, 2
  %52 = getelementptr i8, ptr addrspace(6) %0, i64 %51
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %46, ptr addrspace(6) %52, i32 0, i32 1, i32 0, <256 x i1> %17)
  call void @llvm.hivm.mem.bar.vld.vst()
  %53 = mul i64 %50, 4
  %54 = getelementptr i8, ptr addrspace(6) %5, i64 %53
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %49, ptr addrspace(6) %54, i32 0, i32 2, i32 0, <256 x i1> %19)
  call void @llvm.hivm.mem.bar.vv.all()
  %55 = add i64 %40, 1
  br label %39

56:                                               ; preds = %39
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %56
  %57 = add i64 %9, 1
  br label %8, !llvm.loop !1

58:                                               ; preds = %8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
