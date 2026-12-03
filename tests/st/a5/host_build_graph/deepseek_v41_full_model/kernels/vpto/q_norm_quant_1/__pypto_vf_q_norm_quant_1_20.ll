; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_q_norm_quant_1_20(ptr addrspace(6) %0, i64 %1, i64 %2) #0 {
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 192
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 384
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %50, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %51

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = sub i64 %1, %2
  %12 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 32)
  %13 = extractvalue { <256 x i1>, i32 } %12, 0
  %14 = extractvalue { <256 x i1>, i32 } %12, 1
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %10, i32 1)
  br label %16

16:                                               ; preds = %19, %9
  %17 = phi i64 [ %24, %19 ], [ 0, %9 ]
  %18 = icmp slt i64 %17, %11
  br i1 %18, label %19, label %25

19:                                               ; preds = %16
  %20 = add i64 %2, %17
  %21 = mul i64 %20, 32
  %22 = mul i64 %21, 4
  %23 = getelementptr i8, ptr addrspace(6) %4, i64 %22
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %15, ptr addrspace(6) %23, i32 0, i32 2, i32 0, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vst.vst()
  %24 = add i64 %17, 1
  br label %16

25:                                               ; preds = %16
  %26 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %27 = sub i64 %1, 1
  %28 = trunc i64 %27 to i16
  %29 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %30 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 %28, <256 x i1> %26, i32 1)
  %31 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %29, i16 4, <256 x i1> %26)
  %32 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %29, <128 x i16> %30, <256 x i1> %26)
  %33 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %31, i16 1, <256 x i1> %26)
  %34 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %32, i16 6, <256 x i1> %26)
  %35 = call <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16> %34, <128 x i16> %33, <256 x i1> %26)
  call void @llvm.hivm.mem.bar.vst.vld()
  %36 = getelementptr i16, ptr addrspace(6) %0, i64 0
  br label %37

37:                                               ; preds = %41, %25
  %38 = phi i16 [ %48, %41 ], [ 0, %25 ]
  %39 = phi ptr addrspace(6) [ %47, %41 ], [ %36, %25 ]
  %40 = icmp slt i16 %38, 3
  br i1 %40, label %41, label %49

41:                                               ; preds = %37
  %42 = sext i16 %38 to i64
  %43 = mul i64 %42, 16
  %44 = getelementptr i16, ptr addrspace(6) %5, i64 %43
  %45 = bitcast <128 x i16> %35 to <64 x i32>
  %46 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %44, <64 x i32> %45, <256 x i1> %26)
  %47 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128i16(<128 x i16> %46, ptr addrspace(6) %39, i32 256, i32 1, i32 1, <256 x i1> %26)
  %48 = add i16 %38, 1
  br label %37

49:                                               ; preds = %37
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %49
  %50 = add i64 %7, 1
  br label %6, !llvm.loop !1

51:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
