; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare void @llvm.hivm.sprclr(i16)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <32 x i8> @llvm.hivm.init.vector.align.data()

declare void @llvm.hivm.mem.bar.vld.vst()

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.vcmps.gt.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.le.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <256 x i1> @llvm.hivm.por.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16>, <256 x i1>, i32)

declare <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16>, ptr addrspace(6), <32 x i8>, i32, i32)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.vstar(<32 x i8>, ptr addrspace(6), i32)

define void @__pypto_vf__score_dense_vector_7(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 33792
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 34304
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 16896
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %44, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %45

9:                                                ; preds = %6
  %10 = getelementptr i16, ptr addrspace(6) %3, i64 0
  %11 = getelementptr i16, ptr addrspace(6) %4, i64 0
  %12 = getelementptr i16, ptr addrspace(6) %5, i64 0
  call void @llvm.hivm.sprclr(i16 74)
  %13 = sdiv i64 %1, 128
  %14 = mul i64 %13, 128
  %15 = icmp ne i64 %1, %14
  %16 = icmp slt i64 %1, 0
  %17 = icmp ne i1 %16, false
  %18 = and i1 %15, %17
  %19 = add i64 %13, -1
  %20 = select i1 %18, i64 %19, i64 %13
  %21 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %22 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %10, i32 0, i32 0, i32 0)
  %23 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %11, i32 0, i32 0, i32 0)
  %24 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  call void @llvm.hivm.mem.bar.vld.vst()
  br label %25

25:                                               ; preds = %29, %9
  %26 = phi i64 [ %42, %29 ], [ 0, %9 ]
  %27 = phi <32 x i8> [ %41, %29 ], [ %24, %9 ]
  %28 = icmp slt i64 %26, %20
  br i1 %28, label %29, label %43

29:                                               ; preds = %25
  %30 = mul i64 %26, 128
  %31 = getelementptr i16, ptr addrspace(6) %0, i64 %30
  %32 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %31, i32 0, i32 0, i32 0)
  %33 = trunc i64 %30 to i16
  %34 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %33, i32 0)
  %35 = call <256 x i1> @llvm.hivm.vcmps.gt.u.z.v128i16(<128 x i16> %32, i16 127, <256 x i1> %21)
  %36 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v128i16(<128 x i16> %32, <128 x i16> %22, <256 x i1> %35)
  %37 = call <256 x i1> @llvm.hivm.vcmp.gt.u.z.v128i16(<128 x i16> %32, <128 x i16> %22, <256 x i1> %35)
  %38 = call <256 x i1> @llvm.hivm.vcmp.le.u.z.v128i16(<128 x i16> %34, <128 x i16> %23, <256 x i1> %36)
  %39 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %37, <256 x i1> %38, <256 x i1> %21)
  %40 = call <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16> %34, <256 x i1> %39, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %41 = call <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16> %40, ptr addrspace(6) %12, <32 x i8> %27, i32 1, i32 0)
  call void @llvm.hivm.mem.bar.vv.all()
  %42 = add i64 %26, 1
  br label %25

43:                                               ; preds = %25
  call void @llvm.hivm.mem.bar.vv.all()
  call void @llvm.hivm.vstar(<32 x i8> %27, ptr addrspace(6) %12, i32 0)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %43
  %44 = add i64 %7, 1
  br label %6, !llvm.loop !1

45:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
