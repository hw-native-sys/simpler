; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare void @llvm.hivm.sprclr(i16)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <32 x i8> @llvm.hivm.init.vector.align.data()

declare void @llvm.hivm.mem.bar.vld.vst()

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16>, <256 x i1>, i32)

declare <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16>, ptr addrspace(6), <32 x i8>, i32, i32)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.vstar(<32 x i8>, ptr addrspace(6), i32)

define void @__pypto_vf__score_dense_vector_5(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 33792
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 17408
  br label %5

5:                                                ; preds = %aivscope.latch, %2
  %6 = phi i64 [ %37, %aivscope.latch ], [ 0, %2 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %38

8:                                                ; preds = %5
  %9 = getelementptr i16, ptr addrspace(6) %3, i64 0
  %10 = getelementptr i16, ptr addrspace(6) %4, i64 0
  call void @llvm.hivm.sprclr(i16 74)
  %11 = sdiv i64 %1, 128
  %12 = mul i64 %11, 128
  %13 = icmp ne i64 %1, %12
  %14 = icmp slt i64 %1, 0
  %15 = icmp ne i1 %14, false
  %16 = and i1 %13, %15
  %17 = add i64 %11, -1
  %18 = select i1 %16, i64 %17, i64 %11
  %19 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %20 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %9, i32 0, i32 0, i32 0)
  %21 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  call void @llvm.hivm.mem.bar.vld.vst()
  br label %22

22:                                               ; preds = %26, %8
  %23 = phi i64 [ %35, %26 ], [ 0, %8 ]
  %24 = phi <32 x i8> [ %34, %26 ], [ %21, %8 ]
  %25 = icmp slt i64 %23, %18
  br i1 %25, label %26, label %36

26:                                               ; preds = %22
  %27 = mul i64 %23, 128
  %28 = getelementptr i16, ptr addrspace(6) %0, i64 %27
  %29 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %28, i32 0, i32 0, i32 0)
  %30 = trunc i64 %27 to i16
  %31 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %30, i32 0)
  %32 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v128i16(<128 x i16> %29, <128 x i16> %20, <256 x i1> %19)
  %33 = call <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16> %31, <256 x i1> %32, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %34 = call <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16> %33, ptr addrspace(6) %10, <32 x i8> %24, i32 1, i32 0)
  call void @llvm.hivm.mem.bar.vv.all()
  %35 = add i64 %23, 1
  br label %22

36:                                               ; preds = %22
  call void @llvm.hivm.mem.bar.vv.all()
  call void @llvm.hivm.vstar(<32 x i8> %24, ptr addrspace(6) %10, i32 0)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %36
  %37 = add i64 %6, 1
  br label %5, !llvm.loop !1

38:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
